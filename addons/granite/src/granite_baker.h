#pragma once

#include "granite_mesh.h"

#include <godot_cpp/classes/array_mesh.hpp>
#include <godot_cpp/classes/mesh.hpp>
#include <godot_cpp/classes/node.hpp>
#include <godot_cpp/classes/ref_counted.hpp>

namespace godot {

class GraniteBaker : public RefCounted {
    GDCLASS(GraniteBaker, RefCounted)

protected:
    static void _bind_methods();

public:
    GraniteBaker() = default;
    ~GraniteBaker() override = default;

    // Bake any Godot Mesh (single or multi-surface) into a GraniteMesh cluster LOD DAG.
    static Ref<GraniteMesh> bake_mesh(
        const Ref<Mesh>& p_mesh,
        int32_t p_max_triangles = 128,
        float p_uv_weight = 0.5f,
        float p_normal_weight = 0.5f,
        bool p_protect_uv_seams = true
    );

    // Collect and bake all MeshInstance3D nodes under a scene root (e.g., an instantiated .glb!)
    // Transforms each child mesh into root-local space so a multi-part GLB bakes cleanly into one GraniteMesh.
    static Ref<GraniteMesh> bake_scene_node(
        Node* p_root,
        int32_t p_max_triangles = 128,
        float p_uv_weight = 0.5f,
        float p_normal_weight = 0.5f,
        bool p_protect_uv_seams = true
    );

    // Optimize any ArrayMesh in native C++20 via meshoptimizer (post-transform vertex cache + overdraw +
    // optional conservative border-locked sub-pixel LOD index buffers), preserving ALL vertex attributes
    // including CUSTOM0..3 half-float instance matrices!
    static Ref<ArrayMesh> optimize_mesh_lods(
        const Ref<ArrayMesh>& p_mesh,
        bool p_generate_lods = true,
        float p_lod_error_safety = 2.0f
    );
};

} // namespace godot
