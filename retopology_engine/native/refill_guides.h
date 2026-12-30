// The guides of the shape as places, and those that lie near one patch.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

#include "refill_mesh.h"

namespace {

struct Hub {
    Vector middle;
    double radius;
};

struct Guides {
    // Places at even steps and which way the guide runs there.
    Places places, ways;
    // Where a guide turns a corner.
    Places corners;
    // Small closed guides: irregular points belong inside.
    std::vector<Hub> hubs;
};

constexpr double kNowhere = 1e18;

class NearGuides {
  public:
    // The numbers of the places, of the corners, and irregular points of the mesh round the patch.
    Numbers places, corners, irregular;

    void prepare(const Guides& guides) {
        for (int number : places) {
            x_.push_back(guides.places[number].x);
            y_.push_back(guides.places[number].y);
            z_.push_back(guides.places[number].z);
        }
        const int count = places.size();
        for (int begin = 0; begin < count; begin += kRun) {
            Run run{{}, 0, begin, std::min(count, begin + kRun)};
            run.middle = .5 * (guides.places[places[begin]] + guides.places[places[run.end - 1]]);
            for (int i = begin; i < run.end; i++)
                run.radius = std::max(run.radius, length(guides.places[places[i]] - run.middle));
            run.radius *= 1 + kSlack;
            runs_.push_back(run);
        }
    }

    // Squared, to the nearest place of a guide, or `kNowhere` when none lies within reach.
    double squaredTo(Vector place, double within) const {
        double best = within * within, reach = within;
        bool any = false;
        for (const Run& run : runs_) {
            const double far = run.radius + reach;
            if (dot(place - run.middle, place - run.middle) > far * far * (1 + kSlack)) continue;
            double least = best;
            for (int i = run.begin; i < run.end; i++) least = std::min(least, squared(i, place));
            if (least < best) {
                best = least;
                reach = std::sqrt(best);
                any = true;
            }
        }
        return any ? best : kNowhere;
    }

    // The number of the first place that is so near, or -1.
    int firstWithin(Vector place, double squaredReach) const {
        const double reach = std::sqrt(squaredReach * (1 + 1e-13));
        for (const Run& run : runs_) {
            const double far = run.radius + reach;
            if (dot(place - run.middle, place - run.middle) > far * far * (1 + kSlack)) continue;
            for (int i = run.begin; i < run.end; i++)
                if (squared(i, place) <= squaredReach * (1 + 1e-14)) return places[i];
        }
        return -1;
    }

  private:
    static constexpr int kRun = 16;
    static constexpr double kSlack = 1e-9;

    // Places one after the other and the ball round them.
    struct Run {
        Vector middle;
        double radius;
        int begin, end;
    };

    double squared(int i, Vector place) const {
        const double x = x_[i] - place.x, y = y_[i] - place.y, z = z_[i] - place.z;
        return x * x + y * y + z * z;
    }

    std::vector<double> x_, y_, z_;
    std::vector<Run> runs_;
};

}  // namespace
