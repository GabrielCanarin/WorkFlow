// A triangle mesh turned into voxels, moved out and in, and back into quads: what the nodes Mesh to
// SDF Grid, SDF Grid Offset and Grid to Mesh of Blender do, by the same library (OpenVDB).
#include <openvdb/openvdb.h>
#include <openvdb/tools/Composite.h>
#include <openvdb/tools/LevelSetFilter.h>
#include <openvdb/tools/MeshToVolume.h>
#include <openvdb/tools/ParticlesToLevelSet.h>
#include <openvdb/tools/VolumeToMesh.h>

#include <memory>

#include "api.h"
#include "ranges.h"

namespace {

using openvdb::FloatGrid;
using openvdb::Vec3s;

struct Skin {
    std::vector<Vec3s> points;
    std::vector<openvdb::Vec4I> quads;
};

struct Triangles {
    int64_t pointCount, count;
    const float* points;
    const int32_t* corners;

    // The voxels within `band` of the surface, counted in voxels.
    FloatGrid::Ptr voxels(float size, float band) const {
        std::vector<Vec3s> places(pointCount);
        std::vector<openvdb::Vec3I> triangles(count);
        for (int64_t i = 0; i < pointCount; i++) places[i] = Vec3s(points + 3 * i);
        for (int64_t i = 0; i < count; i++)
            triangles[i] = openvdb::Vec3I(corners[3 * i], corners[3 * i + 1], corners[3 * i + 2]);
        const auto transform = openvdb::math::Transform::createLinearTransform(size);
        return openvdb::tools::meshToLevelSet<FloatGrid>(*transform, places, triangles, band);
    }
};

// Balls as the node Points to SDF Grid makes them: their distances are counted in voxels.
struct Balls {
    using PosType = openvdb::Vec3R;
    const float* places;
    int64_t count;
    float radius, voxelsPerUnit;

    size_t size() const { return size_t(count); }
    void getPos(size_t i, openvdb::Vec3R& place) const {
        place = openvdb::Vec3R(Vec3s(places + 3 * i) * voxelsPerUnit);
    }
    void getPosRad(size_t i, openvdb::Vec3R& place, openvdb::Real& size) const {
        getPos(i, place);
        size = radius * voxelsPerUnit;
    }

    FloatGrid::Ptr voxels(float size) const {
        const FloatGrid::Ptr grid = FloatGrid::create(1.0f);
        openvdb::tools::ParticlesToLevelSet<FloatGrid> filling(*grid);
        filling.setRmin(0.0f);
        filling.setRmax(std::numeric_limits<float>::max());
        filling.rasterizeSpheres(*this);
        filling.finalize();
        grid->transform().postScale(size);
        grid->setGridClass(openvdb::GRID_LEVEL_SET);
        return grid;
    }
};

// The skin of what `make` gives, or null where OpenVDB cannot do it. `sizes`: its points and quads.
template <class Make>
void* skinOf(const Make& make, int64_t* sizes) {
    auto skin = std::make_unique<Skin>();
    const bool finished = done([&] {
        const FloatGrid::Ptr grid = make();
        openvdb::tools::volumeToMesh(*grid, skin->points, skin->quads, 0.0);
    });
    if (!finished) return nullptr;
    sizes[0] = int64_t(skin->points.size());
    sizes[1] = int64_t(skin->quads.size());
    return skin.release();
}

}  // namespace

// The surface after each move, outwards above zero. The skin has to be taken, and is gone then.
API void* voxels_moved(const float* points, int64_t pointCount, const int32_t* triangles,
                       int64_t count, float voxel, float band, const float* moves,
                       int64_t moveCount, int64_t* sizes) {
    const auto moved = [&] {
        const FloatGrid::Ptr grid =
            Triangles{pointCount, count, points, triangles}.voxels(voxel, band);
        for (int64_t i = 0; i < moveCount; i++)
            openvdb::tools::LevelSetFilter<FloatGrid>(*grid).offset(-moves[i]);
        return grid;
    };
    return skinOf(moved, sizes);
}

// The part of the solid within `reach` of one of the places.
API void* voxels_near(const float* points, int64_t pointCount, const int32_t* triangles,
                      int64_t count, const float* places, int64_t placeCount, float reach,
                      float voxel, float band, int64_t* sizes) {
    const auto taken = [&] {
        const FloatGrid::Ptr grid =
            Triangles{pointCount, count, points, triangles}.voxels(voxel, band);
        const FloatGrid::Ptr balls = Balls{places, placeCount, reach, 1.0f / voxel}.voxels(voxel);
        openvdb::tools::csgIntersection(*grid, *balls);
        return grid;
    };
    return skinOf(taken, sizes);
}

API void voxels_take(void* made, float* points, int32_t* quads) {
    const std::unique_ptr<Skin> skin(static_cast<Skin*>(made));
    for (const Vec3s& point : skin->points) points = std::copy_n(point.asPointer(), 3, points);
    // OpenVDB turns its quads the other way round.
    for (const openvdb::Vec4I& quad : skin->quads)
        for (int corner = 3; corner >= 0; corner--) *quads++ = int32_t(quad[corner]);
}
