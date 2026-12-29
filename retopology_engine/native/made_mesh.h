// A mesh made here, for the caller to copy and give back. However large it is, there is room.
#pragma once
#include <vector>

#include "vector.h"

namespace {

struct MadeMesh {
    std::vector<Vector> points;
    // Four corners for each.
    std::vector<int> quads;
};

}  // namespace
