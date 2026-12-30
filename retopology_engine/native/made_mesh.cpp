// Hands a made mesh over to the caller.
#include "made_mesh.h"

#include <algorithm>

#include "api.h"

API void made_mesh_size(const void* made, int* sizes) {
    const auto& mesh = *static_cast<const MadeMesh*>(made);
    sizes[0] = mesh.points.size();
    sizes[1] = mesh.quads.size() / 4;
}

API void made_mesh_copy(const void* made, double* points, int* quads) {
    const auto& mesh = *static_cast<const MadeMesh*>(made);
    std::copy(mesh.points.begin(), mesh.points.end(), vectors(points));
    std::copy(mesh.quads.begin(), mesh.quads.end(), quads);
}

API void made_mesh_free(void* made) {
    delete static_cast<MadeMesh*>(made);
}
